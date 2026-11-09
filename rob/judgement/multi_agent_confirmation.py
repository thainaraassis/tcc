"""Short, conversation-local delivery IDs backed by the existing immutable hash gates."""

import copy
import secrets
from typing import Annotated, Any, Protocol

from pydantic import BaseModel, ConfigDict, Field

from rob.judgement.multi_agent_review import _parse
from rob.model.cache import canonical_json


class SubmitConfirmation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    confirmation_id: Annotated[str, Field(pattern=r"^[0-9a-f]{12}$", max_length=12)]


class HashGate[T](Protocol):
    def invalidate(self) -> None: ...

    def check(self, raw: str, *, response_index: int) -> dict[str, Any]: ...

    def confirm(self, raw: str, *, response_index: int) -> tuple[T | None, dict[str, Any]]: ...


class ConfirmationGate[T]:
    """Consume a one-use ID, then revalidate its full digest in the underlying gate.

    IDs are opaque references, not credentials or shortened hashes. They never select
    a candidate outside this gate and are not restored from a model or checkpoint.
    """

    def __init__(self, gate: HashGate[T], hash_field: str, check_tool: str) -> None:
        self._gate = gate
        self._hash_field = hash_field
        self._check_tool = check_tool
        self._digest: str | None = None
        self.confirmation_id: str | None = None
        self._issued: set[str] = set()

    def invalidate(self) -> None:
        self._digest = self.confirmation_id = None
        self._gate.invalidate()

    def _describe(self, report: dict[str, Any]) -> dict[str, Any]:
        report["message"] = (
            "Confira as pendências e a sustentação dos julgamentos. A checagem não "
            "comprova sustentação clínica. Alterações exigem nova " + self._check_tool + ". "
            "Após can_submit=true, envie somente confirmation_id na ferramenta de entrega, "
            "sozinha em uma resposta posterior. Não envie hashes ou reescreva a avaliação."
        )
        return report

    def check(self, raw: str, *, response_index: int) -> dict[str, Any]:
        self.invalidate()
        report = self._describe(self._gate.check(raw, response_index=response_index))
        if report["can_submit"]:
            identifier = secrets.token_hex(6)
            # Never reissue even in the extremely unlikely event of a local collision.
            if identifier in self._issued:
                self.invalidate()
                raise ValueError("Identificador de confirmação repetido; execução interrompida.")
            self._issued.add(identifier)
            self._digest = report[self._hash_field]
            self.confirmation_id = identifier
            report["confirmation_id"] = identifier
        return report

    def confirm(self, raw: str, *, response_index: int) -> tuple[T | None, dict[str, Any]]:
        identifier, digest = self.confirmation_id, self._digest
        self.confirmation_id = self._digest = None
        reason = None
        try:
            if len(raw) > 128:
                raise ValueError
            submitted = SubmitConfirmation.model_validate(_parse(raw))
        except (ValueError, RecursionError):
            reason = "invalid_confirmation_format"
        else:
            if identifier is None or digest is None:
                reason = "missing_checked_assessment"
            elif submitted.confirmation_id != identifier:
                reason = "confirmation_id_mismatch"
        if reason is not None:
            # Advance/revoke the underlying gate too; a later valid ID cannot revive it.
            _, report = self._gate.confirm("{}", response_index=response_index)
            self.invalidate()
            report["issues"] = {"check_required": True, reason: True}
            report["message"] = (
                "Confirmação inválida ou sem checagem vigente. Nenhuma entrega foi aceita; "
                "a liberação anterior foi revogada. Chame " + self._check_tool + " novamente "
                "com a avaliação completa. Após can_submit=true, copie exatamente seu "
                "confirmation_id de 12 caracteres. Não envie hashes ou campos adicionais."
            )
            return None, report
        answer, report = self._gate.confirm(
            canonical_json({self._hash_field: digest}), response_index=response_index
        )
        report = self._describe(report)
        report["confirmation_id"] = identifier
        return answer, report


def confirmation_tools(schemas: tuple[dict[str, Any], ...]) -> tuple[dict[str, Any], ...]:
    """Change only multi-agent submission arguments; retain full check/exploration schemas."""
    result = copy.deepcopy(schemas)
    for tool in result:
        function = tool["function"]
        if function["name"] in {"submit_assessment", "submit_adjudication"}:
            function["parameters"] = {
                "type": "object",
                "properties": {"confirmation_id": {"type": "string"}},
                "required": ["confirmation_id"],
            }
            function["description"] = (
                "Confirm ONLY confirmation_id from the last cleared report in this conversation. "
                "Call alone in a later response. Do not send hashes or rewrite the draft."
            )
    return result


def confirmation_instruction(text: str) -> str:
    """Replace delivery vocabulary only; preserve the clinical rubric and review procedure."""
    return (
        text.replace("assessment_sha256", "confirmation_id")
        .replace("candidate_sha256", "confirmation_id")
        .replace("<hash from report>", "<ID from report>")
        .replace(
            "<exact hash from the last cleared report>", "<exact ID from the last cleared report>"
        )
        .replace("confirm its hash", "confirm its ID")
    )
