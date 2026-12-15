"""Resolve a model profile and snapshot its effective prompt-run configuration."""

import json
import os
from copy import deepcopy
from pathlib import Path
from typing import Any, Self

from pydantic import model_validator

from rob.judgement.contracts import api_response_schema
from rob.model.client import Parameters
from rob.model.cost import Price, PriceTier
from rob.model.profiles import DEFAULT_MODEL, PROFILES_PATH, ModelProfile, profile_values


class PromptConfig(ModelProfile):
    # Freeze the actual schema with the job; future code changes must not replace it.
    output_schema: dict[str, Any] | None = None

    @model_validator(mode="after")
    def check_output_schema(self) -> Self:
        if self.structured_outputs != (self.output_schema is not None):
            raise ValueError("A configuração de saída estruturada exige seu schema registrado.")
        return self

    @property
    def price(self) -> Price:
        return Price(
            self.input_price,
            self.output_price,
            self.context_limit,
            tuple(
                PriceTier(t.min_input_tokens, t.input_price, t.output_price)
                for t in self.price_tiers
            ),
        )

    def parameters(self) -> Parameters:
        response_format: dict[str, Any] | None = {"type": "json_object"} if self.json_mode else None
        if self.structured_outputs:
            response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": "rob_assessment",
                    "strict": True,
                    "schema": deepcopy(self.output_schema),
                },
            }
        extra: dict[str, Any] = {
            "provider": {
                "only": [self.endpoint],
                "allow_fallbacks": False,
                "require_parameters": True,
                "max_price": {
                    "prompt": self.price_tiers[-1].input_price
                    if self.price_tiers
                    else self.input_price,
                    "completion": self.price_tiers[-1].output_price
                    if self.price_tiers
                    else self.output_price,
                },
            },
            "plugins": [{"id": "context-compression", "enabled": False}],
        }
        if self.reasoning_mode == "tokens":
            extra["reasoning"] = {"max_tokens": self.reasoning_tokens, "exclude": True}
        elif self.reasoning_mode == "effort":
            extra["reasoning"] = {"effort": self.reasoning_effort, "exclude": True}
        return Parameters(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            response_format=response_format,
            extra_body=extra,
            price_override=self.price,
        )

    def snapshot(self) -> dict[str, Any]:
        result = self.model_dump(mode="json")
        # Preserve historical snapshots and cache identities for flat-price profiles.
        if not self.price_tiers:
            result.pop("price_tiers")
        return result

    @classmethod
    def restore(cls, raw: str) -> Self:
        """Never resolve a queued job against a catalog that may have changed."""
        values = json.loads(raw)
        if not isinstance(values, dict) or "profile_version" not in values:
            raise ValueError(
                "A análise foi agendada com uma configuração antiga. Solicite uma nova análise."
            )
        return cls.model_validate(values)

    @classmethod
    def for_model(
        cls, model: str = DEFAULT_MODEL, *, catalog: Path = PROFILES_PATH, **overrides: Any
    ) -> Self:
        return cls._resolve({**profile_values(model, catalog), **overrides})

    @classmethod
    def _resolve(cls, values: dict[str, Any]) -> Self:
        if values.get("structured_outputs"):
            values["output_schema"] = api_response_schema()
        return cls.model_validate(values)

    @classmethod
    def from_environment(cls) -> Self:
        model = os.environ.get("ROB_PROMPT_MODEL", DEFAULT_MODEL)
        catalog = Path(os.environ.get("ROB_PROMPT_PROFILES_FILE", str(PROFILES_PATH)))
        values = profile_values(model, catalog)
        # Preserve existing numeric overrides. Capabilities belong in the catalog.
        for name, convert in {
            "endpoint": str,
            "context_limit": int,
            "output_limit": int,
            "max_tokens": int,
            "input_price": float,
            "output_price": float,
            "temperature": float,
            "reasoning_tokens": int,
            "reasoning_effort": str,
        }.items():
            raw = os.environ.get("ROB_PROMPT_" + name.upper())
            if raw is not None:
                nullable = name in {"temperature", "reasoning_tokens", "reasoning_effort"}
                values[name] = None if nullable and raw.lower() == "null" else convert(raw)
        return cls._resolve(values)
