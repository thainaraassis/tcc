"""Explicit, validated model settings; catalog loading never contacts a provider."""

from pathlib import Path
from typing import Annotated, Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DEFAULT_MODEL = "google/gemini-2.5-flash"
PROFILES_PATH = Path(__file__).with_name("profiles.yaml")
PositiveInt = Annotated[int, Field(gt=0)]
NonNegativeFloat = Annotated[float, Field(ge=0)]


class ImagePolicy(BaseModel):
    """A declared capability and a versioned reservation rule, not measured usage."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    supported: bool
    estimator: Literal["unconfigured", "gemini_2_5_v1", "fixed_v1"]
    tokens_per_image: PositiveInt | None = None

    @model_validator(mode="after")
    def check_rule(self) -> Self:
        if not self.supported and self.estimator != "unconfigured":
            raise ValueError("Um modelo sem visão não deve ter estimativa visual.")
        if (self.estimator == "fixed_v1") != (self.tokens_per_image is not None):
            raise ValueError("A estimativa fixa exige tokens_per_image; as demais não o usam.")
        return self


class PriceTierConfig(BaseModel):
    """Validated whole-request tariff; rates must increase for safe reservations."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)
    min_input_tokens: PositiveInt
    input_price: NonNegativeFloat
    output_price: NonNegativeFloat


class ModelProfile(BaseModel):
    """Fully resolved settings, persisted with each job instead of a catalog pointer.

    Optional request controls are deliberate choices: omission uses provider defaults.
    output_limit is a local ceiling for retries and must fit the selected endpoint.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)
    profile_version: Annotated[str, Field(min_length=1)]
    model: Annotated[str, Field(min_length=1)]
    endpoint: Annotated[str, Field(min_length=1)]
    context_limit: PositiveInt
    output_limit: PositiveInt
    max_tokens: PositiveInt
    input_price: NonNegativeFloat
    output_price: NonNegativeFloat
    price_tiers: tuple[PriceTierConfig, ...] = ()
    temperature: Annotated[float, Field(ge=0, le=2)] | None
    json_mode: bool
    # Absent in historical snapshots: retain their original JSON-object requests.
    structured_outputs: bool = False
    tool_calling: bool = False
    # Request opaque continuity metadata only for profiles that require it.
    tool_reasoning_continuity: bool = False
    reasoning_mode: Literal["omit", "tokens", "effort"]
    reasoning_tokens: Annotated[int, Field(ge=0)] | None
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"] | None
    images: ImagePolicy

    @field_validator("price_tiers", mode="before")
    @classmethod
    def parse_price_tiers(cls, value: Any) -> Any:
        return tuple(value) if isinstance(value, list) else value

    @model_validator(mode="after")
    def check_limits(self) -> Self:
        threshold, input_rate, output_rate = 0, self.input_price, self.output_price
        for tier in self.price_tiers:
            if (
                tier.min_input_tokens <= threshold
                or tier.min_input_tokens >= self.context_limit
                or tier.input_price < input_rate
                or tier.output_price < output_rate
            ):
                raise ValueError("As faixas de preço devem ter limites e tarifas crescentes.")
            threshold, input_rate, output_rate = (
                tier.min_input_tokens,
                tier.input_price,
                tier.output_price,
            )
        if self.structured_outputs and not self.json_mode:
            raise ValueError("Saída com schema exige json_mode habilitado.")
        if self.max_tokens > self.output_limit or self.max_tokens >= self.context_limit:
            raise ValueError("A saída solicitada excede os limites configurados.")
        if self.reasoning_mode == "tokens":
            if self.reasoning_tokens is None or self.reasoning_tokens >= self.max_tokens:
                raise ValueError("O limite de raciocínio deve ser menor que o de saída.")
        elif self.reasoning_tokens is not None:
            raise ValueError("Este modo de raciocínio não usa reasoning_tokens.")
        if (self.reasoning_mode == "effort") != (self.reasoning_effort is not None):
            raise ValueError("O modo effort exige reasoning_effort; os demais não o usam.")
        return self


def profile_values(model: str, path: Path = PROFILES_PATH) -> dict[str, Any]:
    """Read one complete entry; an unknown model never inherits the initial profile."""
    try:
        catalog = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError("Não foi possível ler o catálogo de perfis de modelos.") from exc
    if not isinstance(catalog, dict) or model not in catalog:
        raise ValueError(f"Modelo sem perfil configurado: {model}.")
    entry = catalog[model]
    if not isinstance(entry, dict):
        raise ValueError("O perfil do modelo deve conter uma configuração completa.")
    if "model" in entry:
        raise ValueError("Informe o identificador do modelo apenas na chave do catálogo.")
    return {"model": model, **entry}
