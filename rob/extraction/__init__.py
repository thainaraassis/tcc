"""The `TextExtractor` port and its registry.

One extraction of one PDF. Which tool produced it is a column on `document`,
not a branch in the code: comparing two extractors (experiment E3) is two
rows for the same article, and the comparison is a query.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from rob.extraction.pages import check_offsets, join_pages

__all__ = ["EXTRACTORS", "ExtractedText", "TextExtractor", "from_pages", "get", "register"]


@dataclass(frozen=True, slots=True)
class ExtractedText:
    """The text of one PDF, plus where each page starts inside it.

    Judgement offsets index into `text`, so this string is what the screen
    renders and what the citation locator searches.
    """

    text: str
    page_offsets: list[int]
    warnings: tuple[str, ...] = field(default_factory=tuple)

    @property
    def page_count(self) -> int:
        return len(self.page_offsets)

    @property
    def char_count(self) -> int:
        return len(self.text)


def from_pages(pages: list[str], warnings: tuple[str, ...] = ()) -> ExtractedText:
    """Build an `ExtractedText` from per-page texts, checking it as it goes."""
    text, offsets = join_pages(pages)
    check_offsets(text, offsets)
    return ExtractedText(text=text, page_offsets=offsets, warnings=warnings)


@runtime_checkable
class TextExtractor(Protocol):
    """Bytes of a PDF in, text and page offsets out. No I/O beyond the bytes.

    `name` and `version` are stored on the document: two extractions of the
    same article are told apart by them, and changing a version means a new
    document rather than a rewritten one.
    """

    name: str
    version: str

    def extract(self, content: bytes) -> ExtractedText: ...


EXTRACTORS: dict[str, type[TextExtractor]] = {}


def register(extractor: type[TextExtractor]) -> type[TextExtractor]:
    """Decorator that puts an extractor in the registry under its name."""
    if extractor.name in EXTRACTORS:
        raise ValueError(f"two extractors are called {extractor.name!r}")
    EXTRACTORS[extractor.name] = extractor
    return extractor


def get(name: str) -> TextExtractor:
    """The registered extractor, built. Raises with the known names if absent."""
    if name not in EXTRACTORS:
        known = ", ".join(sorted(EXTRACTORS)) or "none registered"
        raise KeyError(f"no extractor called {name!r}; known: {known}")
    return EXTRACTORS[name]()
