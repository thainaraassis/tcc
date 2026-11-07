"""Adjudication contracts; local constraints are stricter than provider schemas."""

from copy import deepcopy
from decimal import Decimal
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from rob.domain import Domain
from rob.judgement.single_agent_tools import _function_schema, tool_schemas

Hash = Annotated[str, Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")]
Identifier = Annotated[str, Field(min_length=1, max_length=80)]
ReviewText = Annotated[str, Field(min_length=1, max_length=2000)]
MAX_ADJUDICATION_CHARACTERS = 240000
MAX_ASSESSMENT_CHARACTERS = 160000

ParticipantRole = Literal["reviewer_a", "reviewer_b", "adjudicator"]
Money = Annotated[float, Field(gt=0, le=15)]


class ParticipantLimits(BaseModel):
    """Operational ceilings; the two reviewers share the same immutable limits."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)
    max_calls: Annotated[int, Field(ge=3, le=6)] = 6
    max_tools: Annotated[int, Field(ge=3, le=12)] = 12
    max_repairs: Annotated[int, Field(ge=0, le=2)] = 2
    max_input_tokens: Annotated[int, Field(gt=0, le=1800000)] = 600000
    max_seconds: Annotated[float, Field(gt=0, le=600)] = 600.0


class MultiAgentPolicy(BaseModel):
    """Versioned finite limits; monetary caps always come from explicit configuration."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)
    version: Literal["multi-agent-adjudicated-v1", "multi-agent-adjudicated-v2"] = (
        "multi-agent-adjudicated-v1"
    )
    reviewer: ParticipantLimits = Field(default_factory=ParticipantLimits)
    adjudicator: ParticipantLimits = Field(default_factory=ParticipantLimits)
    max_calls: Annotated[int, Field(ge=3, le=18)] = 18
    max_tools: Annotated[int, Field(ge=3, le=36)] = 36
    max_repairs: Annotated[int, Field(ge=0, le=6)] = 6
    max_input_tokens: Annotated[int, Field(gt=0, le=5400000)] = 1800000
    max_seconds: Annotated[float, Field(gt=0, le=1800)] = 1800.0
    reviewer_cost_cap_usd: Money
    adjudicator_cost_cap_usd: Money
    cost_cap_usd: Money

    @model_validator(mode="after")
    def monetary_limits(self) -> Self:
        if self.version == "multi-agent-adjudicated-v1" and (
            self.reviewer.max_input_tokens > 600000
            or self.adjudicator.max_input_tokens > 600000
            or self.max_input_tokens > 1800000
        ):
            raise ValueError("A política v1 mantém os limites originais de tokens acumulados.")
        if max(self.reviewer_cost_cap_usd, self.adjudicator_cost_cap_usd) > self.cost_cap_usd:
            raise ValueError("O teto individual deve caber no teto da execução.")
        # Compare configured decimal amounts, without binary addition rejecting 3 * 0.30 = 0.90.
        individual_sum = 2 * Decimal(str(self.reviewer_cost_cap_usd)) + Decimal(
            str(self.adjudicator_cost_cap_usd)
        )
        if Decimal(str(self.cost_cap_usd)) > individual_sum:
            raise ValueError("O teto da execução não pode superar a soma dos tetos individuais.")
        return self

    def limits(self, role: ParticipantRole) -> ParticipantLimits:
        return self.adjudicator if role == "adjudicator" else self.reviewer

    def cost_cap(self, role: ParticipantRole) -> float:
        return (
            self.adjudicator_cost_cap_usd if role == "adjudicator" else self.reviewer_cost_cap_usd
        )


class MultiAgentCallContext(BaseModel):
    """Controller-supplied identity, resolved against persisted state before dispatch."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    task_id: Annotated[int, Field(gt=0)]
    participant_id: Annotated[int, Field(gt=0)]
    role: ParticipantRole


class DomainAdjudication(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    evidence_review: ReviewText
    resolution: ReviewText
    considered_segment_ids: list[Identifier] = Field(max_length=24)
    considered_image_ids: list[Identifier] = Field(max_length=24)

    @field_validator("evidence_review", "resolution")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("O registro de revisão não pode conter apenas espaços.")
        return value

    @field_validator("considered_segment_ids", "considered_image_ids")
    @classmethod
    def unique_ids(cls, values: list[str]) -> list[str]:
        if len(values) != len(set(values)):
            raise ValueError("Identificadores repetidos no registro de revisão.")
        return values


class AdjudicationDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    # The shared assessment checker remains the authority for clinical output fields.
    assessment: dict[str, dict[str, Any]]
    review: dict[str, DomainAdjudication]

    @model_validator(mode="after")
    def complete_domains(self) -> Self:
        if set(self.assessment) != set(Domain) or set(self.review) != set(Domain):
            raise ValueError("A avaliação e o registro devem conter exatamente D1 a D7.")
        required = {
            "citations",
            "visual_evidence",
            "judgement",
            "justification",
            "missing_information",
        }
        if any(set(value) != required for value in self.assessment.values()):
            raise ValueError("Cada domínio deve conter os cinco campos obrigatórios da avaliação.")
        return self


class AdjudicationContext(BaseModel):
    """Controller-owned binding to the input and ordered, checked source candidates."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    input_sha256: Hash
    candidate_hashes: tuple[Hash, Hash]
    scope: str


class SubmitAdjudication(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    candidate_sha256: Hash


def adjudication_tool_schemas() -> tuple[dict[str, Any], ...]:
    """Preserve exploration tools and replace only the two delivery tools."""
    existing = tool_schemas()
    assessment = deepcopy(
        next(
            t["function"]["parameters"]
            for t in existing
            if t["function"]["name"] == "check_assessment"
        )
    )
    review = _function_schema(DomainAdjudication.model_json_schema())
    schema = {
        "type": "object",
        "properties": {
            "assessment": assessment,
            "review": {
                "type": "object",
                "properties": {str(d): deepcopy(review) for d in Domain},
                "required": [str(d) for d in Domain],
            },
        },
        "required": ["assessment", "review"],
    }
    delivery = (
        (
            "check_adjudication",
            "Check the COMPLETE assessment and decision review for D1 through D7. "
            "Call alone. This checks structure and textual evidence, not clinical support. "
            "Read the report before confirming. Every change requires a new check.",
            schema,
        ),
        (
            "submit_adjudication",
            "Confirm ONLY candidate_sha256 from the last cleared adjudication report. "
            "Call alone in a later response. Do not rewrite the assessment or review.",
            _function_schema(SubmitAdjudication.model_json_schema()),
        ),
    )
    return (
        *(
            deepcopy(t)
            for t in existing
            if t["function"]["name"] in {"search_article", "read_segments", "verify_citations"}
        ),
        *(
            {
                "type": "function",
                "function": {"name": name, "description": description, "parameters": parameters},
            }
            for name, description, parameters in delivery
        ),
    )
