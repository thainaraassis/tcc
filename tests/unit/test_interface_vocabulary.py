"""RNF-13: no implementation jargon reaches the interface.

This test deliberately exists before the screens do. While there is no template
it passes trivially; the day the first screen is born the rule is already in
place — the opposite of trying to clean up the vocabulary afterwards.

The forbidden terms are in Portuguese and English because both leak: the code is
written in English and the interface is written in Portuguese, so the boundary is
exactly where jargon slips through.
"""

import re
from pathlib import Path

TEMPLATES = Path(__file__).resolve().parents[2] / "rob" / "web" / "templates"

FORBIDDEN = [
    "pipeline",
    "job",
    "prompt",
    "token",
    "endpoint",
    "backend",
    "upload",
    "parse",
    "banco de documentos",
    "estágio",
    "raw",
    "extracted",
    "verified",
]


def test_no_implementation_jargon_in_templates():
    found: list[str] = []
    for path in TEMPLATES.rglob("*.html"):
        text = path.read_text(encoding="utf-8").lower()
        # Ignore whatever sits inside {{ }} and {% %}: that is code, not read text.
        visible = re.sub(r"\{[{%].*?[%}]\}", " ", text, flags=re.DOTALL)
        found += [
            f"{path.name}: '{term}'"
            for term in FORBIDDEN
            if re.search(rf"\b{re.escape(term)}\b", visible)
        ]

    assert not found, "Implementation jargon visible in the interface:\n" + "\n".join(found)
