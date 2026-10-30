"""Versioned response contract; clinical labels and technical failures are separate."""

from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from rob.domain import Domain, Judgement

Text = Annotated[str, Field(min_length=1, max_length=12000)]


class CitationOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    segment_id: Annotated[str, Field(min_length=1, max_length=80)]
    quote: Text


class VisualEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    image_id: Annotated[str, Field(min_length=1, max_length=80)]
    observation: Text


class Assessment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    domain: Domain
    citations: list[CitationOutput] = Field(max_length=12)
    visual_evidence: list[VisualEvidence] = Field(default_factory=list, max_length=12)
    judgement: Judgement
    justification: Text
    missing_information: list[Text] = Field(max_length=12)


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    assessments: list[Assessment] = Field(min_length=1, max_length=7)

    @model_validator(mode="after")
    def unique_domains(self) -> "Answer":
        domains = [a.domain for a in self.assessments]
        if len(domains) != len(set(domains)):
            raise ValueError("Repeated domain")
        return self


def response_schema() -> dict[str, Any]:
    """Require every output field on the wire without rewriting historical responses."""
    schema = Answer.model_json_schema()
    # visual_evidence remains optional in the local reader for older text-only results.
    # New requests require an explicit list, just like citations and missing_information.
    assessment = schema["$defs"]["Assessment"]
    assessment["required"] = list(assessment["properties"])
    return schema


def api_response_schema() -> dict[str, Any]:
    """Constrain structure at the provider; enforce size limits locally.

    Nested length bounds can exceed a provider's schema compiler capacity. Keep
    those bounds in Answer and the prompt, but omit them from constrained decoding.
    Required fields, types, enums and rejection of additional fields remain intact.
    """
    schema = response_schema()

    def remove_size_bounds(value: Any) -> None:
        if isinstance(value, dict):
            for key in ("minLength", "maxLength", "minItems", "maxItems"):
                value.pop(key, None)
            for child in value.values():
                remove_size_bounds(child)
        elif isinstance(value, list):
            for child in value:
                remove_size_bounds(child)

    remove_size_bounds(schema)
    return schema
