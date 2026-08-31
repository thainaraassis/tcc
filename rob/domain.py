"""RoB 1.0 concepts: domains, judgements and citations. 

Domains and bias categories come from table 8.5.a of the Cochrane Handbook,
version 5.1.0, chapter 8. The current edition dropped RoB 1.0.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class Domain(StrEnum):
    """The seven domains of Cochrane RoB 1.0."""

    D1 = "D1"
    D2 = "D2"
    D3 = "D3"
    D4 = "D4"
    D5 = "D5"
    D6 = "D6"
    D7 = "D7"

    @property
    def label(self) -> str:
        return _LABELS[self]

    @property
    def bias(self) -> str:
        return _BIASES[self]


_LABELS: dict[Domain, str] = {
    Domain.D1: "Geração da sequência aleatória",
    Domain.D2: "Ocultação da alocação",
    Domain.D3: "Cegamento de participantes e pessoal",
    Domain.D4: "Cegamento da avaliação de desfecho",
    Domain.D5: "Dados de desfecho incompletos",
    Domain.D6: "Relato seletivo",
    Domain.D7: "Outras fontes de viés",
}

_BIASES: dict[Domain, str] = {
    Domain.D1: "viés de seleção",
    Domain.D2: "viés de seleção",
    Domain.D3: "viés de performance",
    Domain.D4: "viés de detecção",
    Domain.D5: "viés de atrito",
    Domain.D6: "viés de relato",
    Domain.D7: "outro viés",
}


class Judgement(StrEnum):
    """The three possible judgements for a domain."""

    LOW = "low"
    HIGH = "high"
    UNCLEAR = "unclear"


class Match(StrEnum):
    """How the quoted passage was located in the article text."""

    EXACT = "exact"
    APPROXIMATE = "approximate"
    ABSENT = "absent"


class DecisionState(StrEnum):
    """State of the human decision on a domain."""

    DRAFT = "draft"
    CONFIRMED = "confirmed"
    CHANGED = "changed"


# Minimum length for a passage to count as evidence.
MIN_QUOTE_CHARS = 40


@dataclass(frozen=True, slots=True)
class Citation:
    """A passage of the article offered as evidence for a judgement."""

    quote: str
    start_char: int | None
    end_char: int | None
    page: int | None
    match: Match
    similarity: float

    @property
    def evidence_located(self) -> bool:
        return self.match is not Match.ABSENT and len(self.quote) >= MIN_QUOTE_CHARS


@dataclass(frozen=True, slots=True)
class DomainJudgement:
    """The system's output for one domain: what it decided, why, and where it read."""

    domain: Domain
    judgement: Judgement
    justification: str
    citation: Citation
