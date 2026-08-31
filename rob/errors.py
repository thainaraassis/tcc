"""Error codes and the text the reviewer reads.

All user-facing error copy lives here.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class ErrorCode(StrEnum):
    NOT_A_PDF = "NOT_A_PDF"
    PDF_PROTECTED = "PDF_PROTECTED"
    PDF_CORRUPT = "PDF_CORRUPT"
    FILE_TOO_LARGE = "FILE_TOO_LARGE"
    BATCH_TOO_LARGE = "BATCH_TOO_LARGE"
    TEXT_UNREADABLE = "TEXT_UNREADABLE"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"


@dataclass(frozen=True, slots=True)
class Message:
    """Shown to the reviewer."""

    title: str
    what_to_do: str


MESSAGES: dict[ErrorCode, Message] = {
    ErrorCode.NOT_A_PDF: Message(
        "Este arquivo não parece ser um PDF.",
        "Confira se o arquivo abre no seu computador e envie novamente.",
    ),
    ErrorCode.PDF_PROTECTED: Message(
        "Este PDF está protegido por senha.",
        "Abra o arquivo, salve uma cópia sem senha e envie essa cópia.",
    ),
    ErrorCode.PDF_CORRUPT: Message(
        "Não foi possível abrir este PDF.",
        "O arquivo pode estar danificado. Tente baixá-lo novamente da fonte original.",
    ),
    ErrorCode.FILE_TOO_LARGE: Message(
        "Este arquivo é grande demais.",
        "O limite é de 50 MB por artigo.",
    ),
    ErrorCode.BATCH_TOO_LARGE: Message(
        "São muitos arquivos de uma vez.",
        "Envie em grupos menores; assim você também acompanha melhor o andamento.",
    ),
    ErrorCode.TEXT_UNREADABLE: Message(
        "Não foi possível ler o texto deste PDF.",
        "Ele parece conter apenas imagens. Se tiver outra versão do artigo, envie essa.",
    ),
    ErrorCode.MODEL_UNAVAILABLE: Message(
        "O serviço de análise não respondeu.",
        "Isso costuma ser temporário. Tente novamente em alguns minutos.",
    ),
}
