"""Send model requests and expose responses through a shared async interface.

It handles transport, response metadata and cost reporting, not RoB prompt
construction or validation of the model's judgement.

The prompt service owns caching, budget reservations, persistence and retries
so every paid attempt is recorded. RetryingClient is an optional wrapper for
other callers; RecordedClient replays explicit fixtures without network access.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import random
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Final, Protocol

from rob.model.cost import CostSource, Price, estimate_cost, load_prices

OPENROUTER_BASE_URL: Final = "https://openrouter.ai/api/v1"


@dataclass(frozen=True, slots=True)
class ImageAttachment:
    """Verified image bytes; audit records use their digest instead of base64."""

    id: str
    data: bytes = field(repr=False)
    mime_type: str
    width: int
    height: int

    def metadata(self) -> dict[str, Any]:
        return {
            "image_id": self.id,
            "sha256": hashlib.sha256(self.data).hexdigest(),
            "mime_type": self.mime_type,
            "width": self.width,
            "height": self.height,
        }


@dataclass(frozen=True, slots=True)
class ToolCall:
    """A provider request to a named local tool; arguments remain untrusted JSON."""

    id: str
    name: str
    arguments: str

    def as_payload(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        }


@dataclass(frozen=True, slots=True)
class Message:
    """Text and optional local images, sent together in one API message."""

    role: str
    content: str
    images: tuple[ImageAttachment, ...] = ()
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    reasoning_details: tuple[dict[str, Any], ...] = ()

    def _tool_fields(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        if self.tool_calls:
            result["tool_calls"] = [call.as_payload() for call in self.tool_calls]
        if self.tool_call_id is not None:
            result["tool_call_id"] = self.tool_call_id
        if self.reasoning_details:
            result["reasoning_details"] = list(self.reasoning_details)
        return result

    def as_payload(self) -> dict[str, Any]:
        if not self.images:
            return {"role": self.role, "content": self.content, **self._tool_fields()}
        parts: list[dict[str, Any]] = [{"type": "text", "text": self.content}]
        for attachment in self.images:
            parts.append({"type": "text", "text": f"image_id: {attachment.id}"})
            encoded = base64.b64encode(attachment.data).decode("ascii")
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{attachment.mime_type};base64,{encoded}",
                    },
                }
            )
        return {"role": self.role, "content": parts, **self._tool_fields()}

    def as_record(self) -> dict[str, Any]:
        """Keep requests auditable without copying binary data into each ledger row."""
        record: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.images:
            record["images"] = [image.metadata() for image in self.images]
        record.update(self._tool_fields())
        return record


@dataclass(frozen=True, slots=True)
class Parameters:
    """Request settings and optional pinned accounting; both enter the cache key."""

    model: str
    temperature: float | None = 0.0
    top_p: float | None = None
    max_tokens: int | None = None
    seed: int | None = None
    response_format: Mapping[str, Any] | None = None
    extra_body: Mapping[str, Any] | None = None
    # Local accounting only; never forwarded to the provider.
    price_override: Price | None = None
    tools: tuple[dict[str, Any], ...] = ()
    tool_choice: str | Mapping[str, Any] | None = None

    def canonical(self) -> dict[str, Any]:
        """The stable dict that goes into the cache key."""
        result: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
            "response_format": (
                dict(self.response_format) if self.response_format is not None else None
            ),
            "extra_body": dict(self.extra_body) if self.extra_body is not None else None,
        }
        if self.price_override is not None:
            result["price_override"] = asdict(self.price_override)
            if not self.price_override.tiers:
                result["price_override"].pop("tiers")
        if self.tools:
            result["tools"] = list(self.tools)
        if self.tool_choice is not None:
            result["tool_choice"] = self.tool_choice
        return result


@dataclass(frozen=True, slots=True)
class ModelResponse:
    """Model text and accounting metadata; missing usage or cost remains None."""

    text: str
    input_tokens: int | None
    output_tokens: int | None
    cost_usd: float | None
    cost_source: CostSource
    latency_ms: int
    model: str
    cache_hit: bool = False
    finish_reason: str = "stop"
    generation_id: str | None = None
    upstream_provider: str | None = None
    usage: Mapping[str, Any] | None = None
    # Preserve inline provider failures for local diagnosis without exposing them in the UI.
    provider_error: Mapping[str, Any] | None = None
    native_finish_reason: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    reasoning_details: tuple[dict[str, Any], ...] = ()

    def as_cached(self) -> ModelResponse:
        """Preserve generation metadata, but record no new charge or API latency."""
        return replace(self, cost_usd=0.0, latency_ms=0, cache_hit=True)


class ModelClient(Protocol):
    """Shared interface for live calls, wrappers and offline test fixtures."""

    provider: str

    async def complete(self, messages: Sequence[Message], params: Parameters) -> ModelResponse: ...


class ModelError(Exception):
    """A failed call with retry and billing information for the caller.

    retryable permits another attempt only when charge_unknown is false.
    retry_after is the server's minimum waiting time in seconds. Uncertain
    charges require reconciliation instead of an automatic resend.
    """

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        charge_unknown: bool = False,
        retry_after: float = 0,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.charge_unknown = charge_unknown
        self.retry_after = retry_after


# ---------------------------------------------------------------- transport


def _retry_after_seconds(raw: str) -> float:
    """Accept Retry-After seconds or an HTTP date; ignore invalid/nonfinite values."""
    try:
        seconds = float(raw)
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(raw)
            seconds = (retry_at - datetime.now(UTC)).total_seconds()
        except (TypeError, ValueError, OverflowError):
            return 0.0
    return max(0.0, seconds) if math.isfinite(seconds) else 0.0


class OpenRouterClient:
    """Send one non-streaming chat request."""

    provider = "openrouter"

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = OPENROUTER_BASE_URL,
        provider: str | None = None,
        prices: dict[str, Price] | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        from openai import AsyncOpenAI

        self._client = AsyncOpenAI(
            api_key=api_key, base_url=base_url, timeout=timeout_s, max_retries=0
        )
        self._prices = prices if prices is not None else load_prices()
        if provider is not None:
            self.provider = provider

    async def complete(self, messages: Sequence[Message], params: Parameters) -> ModelResponse:
        """Submit one request and return text/metadata without interpreting the judgement."""
        from openai import APIConnectionError, APIStatusError

        started = time.monotonic()
        request: dict[str, Any] = {
            "model": params.model,
            "messages": [m.as_payload() for m in messages],
        }
        for name, value in (
            ("temperature", params.temperature),
            ("top_p", params.top_p),
            ("max_tokens", params.max_tokens),
            ("seed", params.seed),
            ("response_format", params.response_format),
            ("extra_body", params.extra_body),
            ("tools", list(params.tools) if params.tools else None),
            ("tool_choice", params.tool_choice),
        ):
            if value is not None:
                request[name] = value

        try:
            completion = await self._client.chat.completions.create(**request)
        except APIConnectionError as exc:
            raise ModelError(
                "Conexão interrompida; confira a cobrança antes de repetir.",
                charge_unknown=True,
            ) from exc
        except APIStatusError as exc:
            # Only an explicit rate-limit rejection is automatically retryable.
            # Timeouts and server errors may have occurred after billable work.
            detail = ""
            body = exc.body
            if isinstance(body, dict):
                error = body.get("error", body)
                metadata = error.get("metadata") if isinstance(error, dict) else None
                if (
                    exc.status_code == 404
                    and isinstance(metadata, dict)
                    and metadata.get("failed_routing_step") == "Filter by Tool Compatibility"
                ):
                    # Explain a known routing failure without echoing arbitrary provider
                    # text, which may contain request data or credentials.
                    detail = (
                        " Nenhuma rota aceita a escolha de ferramentas solicitada;"
                        " revisar a compatibilidade antes de repetir."
                    )
            raise ModelError(
                f"O serviço de análise respondeu com erro HTTP {exc.status_code}.{detail}",
                retryable=exc.status_code == 429,
                charge_unknown=exc.status_code >= 500 or exc.status_code == 408,
                retry_after=_retry_after_seconds(exc.response.headers.get("Retry-After", "0")),
            ) from exc

        latency_ms = int((time.monotonic() - started) * 1000)
        usage = completion.usage
        input_tokens = usage.prompt_tokens if usage else None
        output_tokens = usage.completion_tokens if usage else None

        # Prefer a valid provider-reported charge over our local estimate.
        # Invalid reported costs remain unknown rather than appearing free.
        cost_usd: float | None
        cost_source: CostSource
        reported = getattr(usage, "cost", None) if usage else None
        if reported is not None:
            try:
                parsed_cost = float(reported)
            except (TypeError, ValueError):
                parsed_cost = float("nan")
            if math.isfinite(parsed_cost) and parsed_cost >= 0:
                cost_usd, cost_source = parsed_cost, CostSource.PROVIDER
            else:
                cost_usd, cost_source = None, CostSource.UNKNOWN
        elif input_tokens is not None and output_tokens is not None:
            cost_usd, cost_source = estimate_cost(
                params.model,
                input_tokens,
                output_tokens,
                {params.model: params.price_override} if params.price_override else self._prices,
            )
        else:
            cost_usd, cost_source = None, CostSource.UNKNOWN

        if getattr(completion, "error", None) or not completion.choices:
            raise ModelError("Resposta de erro recebida do serviço.", charge_unknown=True)
        choice = completion.choices[0]
        raw_error = getattr(choice, "error", None)

        return ModelResponse(
            text=completion.choices[0].message.content or "",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost_usd,
            cost_source=cost_source,
            latency_ms=latency_ms,
            model=completion.model,
            finish_reason=(
                "error"
                if getattr(choice, "error", None)
                else "refusal"
                if choice.message.refusal
                else choice.finish_reason
            ),
            generation_id=completion.id,
            upstream_provider=getattr(completion, "provider", None),
            usage=usage.model_dump() if usage else None,
            provider_error=(
                dict(raw_error)
                if isinstance(raw_error, Mapping)
                else {"message": str(raw_error)}
                if raw_error is not None
                else None
            ),
            native_finish_reason=getattr(choice, "native_finish_reason", None),
            tool_calls=tuple(
                ToolCall(call.id, call.function.name, call.function.arguments)
                for call in (choice.message.tool_calls or [])
                if call.type == "function"
            ),
            reasoning_details=tuple(getattr(choice.message, "reasoning_details", None) or []),
        )

    async def close(self) -> None:
        await self._client.close()


# ---------------------------------------------------------------- retry


@dataclass
class RetryingClient:
    """Retry explicitly retryable failures with known billing status."""

    inner: ModelClient
    attempts: int = 4
    base_delay_s: float = 1.0
    max_delay_s: float = 30.0
    _random: random.Random = field(default_factory=random.Random)

    def __post_init__(self) -> None:
        if self.attempts < 1 or not all(
            math.isfinite(value) and value >= 0 for value in (self.base_delay_s, self.max_delay_s)
        ):
            raise ValueError("Retry attempts must be positive and delays finite and nonnegative")

    @property
    def provider(self) -> str:
        return self.inner.provider

    async def complete(self, messages: Sequence[Message], params: Parameters) -> ModelResponse:
        for attempt in range(1, self.attempts + 1):
            try:
                return await self.inner.complete(messages, params)
            except ModelError as exc:
                if not exc.retryable or exc.charge_unknown or attempt == self.attempts:
                    raise
                ceiling = min(self.max_delay_s, self.base_delay_s * 2 ** (attempt - 1))
                await asyncio.sleep(max(exc.retry_after, self._random.uniform(0, ceiling)))
        raise AssertionError("Retry loop exhausted without returning or raising")


# ---------------------------------------------------------------- testing


class RecordedClient:
    """Replay supplied responses for exact requests without calling any API."""

    provider = "recorded"

    def __init__(self, recordings: Mapping[str, ModelResponse]) -> None:
        self._recordings = dict(recordings)
        self.calls: list[tuple[list[Message], Parameters]] = []

    @classmethod
    def from_directory(cls, directory: Path) -> RecordedClient:
        """Load every `*.json` recording in a fixture directory."""
        recordings: dict[str, ModelResponse] = {}
        for path in sorted(directory.glob("*.json")):
            raw = json.loads(path.read_text(encoding="utf-8"))
            recordings[path.stem] = ModelResponse(
                text=raw["text"],
                input_tokens=raw.get("input_tokens"),
                output_tokens=raw.get("output_tokens"),
                cost_usd=raw.get("cost_usd"),
                cost_source=CostSource(raw.get("cost_source", "unknown")),
                latency_ms=raw.get("latency_ms", 0),
                model=raw.get("model", "recorded"),
                cache_hit=raw.get("cache_hit", False),
                finish_reason=raw.get("finish_reason", "stop"),
                generation_id=raw.get("generation_id"),
                upstream_provider=raw.get("upstream_provider"),
                usage=raw.get("usage"),
                provider_error=raw.get("provider_error"),
                native_finish_reason=raw.get("native_finish_reason"),
                tool_calls=tuple(ToolCall(**call) for call in raw.get("tool_calls", [])),
                reasoning_details=tuple(raw.get("reasoning_details", [])),
            )
        return cls(recordings)

    async def complete(self, messages: Sequence[Message], params: Parameters) -> ModelResponse:
        self.calls.append((list(messages), params))
        key = self.request_key(messages, params)
        if key not in self._recordings:
            raise ModelError(f"no recording for {key!r}; record it before asserting on it")
        return self._recordings[key]

    @staticmethod
    def request_key(messages: Sequence[Message], params: Parameters) -> str:
        """Hash every message and parameter, avoiding prefix collisions in fixtures."""
        payload = json.dumps(
            {"messages": [m.as_record() for m in messages], "parameters": params.canonical()},
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
