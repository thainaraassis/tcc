"""Tests for page offsets: building them, querying them, and refusing bad ones.

The failure these guard against is specific: an offset that is off by one
puts the first line of page 8 on page 7, and the reviewer sees the system
claim it read something where it did not.
"""

from __future__ import annotations

import pytest

from rob.extraction import from_pages
from rob.extraction.pages import (
    PAGE_SEPARATOR,
    check_offsets,
    join_pages,
    page_of,
    page_span,
)

ARTICLE = [
    "Patients were randomly assigned in a 1:1 ratio.",
    "Outcome assessors were blinded to the assignment.",
    "Of the 412 screened, 340 were randomised.",
]


# ---------------------------------------------------------------- building


def test_the_offsets_are_where_the_pages_start() -> None:
    text, offsets = join_pages(["abc", "de", "f"])

    assert text == f"abc{PAGE_SEPARATOR}de{PAGE_SEPARATOR}f"
    assert offsets == [0, 5, 9]
    for page, start in enumerate(offsets):
        assert text[start:].startswith(["abc", "de", "f"][page])


def test_every_page_reads_back_exactly(  # the round trip that matters
) -> None:
    text, offsets = join_pages(ARTICLE)
    for number, expected in enumerate(ARTICLE, start=1):
        start, end = page_span(offsets, number, len(text))
        assert text[start:end] == expected


def test_an_empty_page_still_gets_an_offset() -> None:
    """A page that extracts as nothing must not collapse into its neighbour."""
    text, offsets = join_pages(["um", "", "tres"])

    assert len(offsets) == 3
    assert offsets == sorted(set(offsets)), "the separator keeps them apart"
    assert page_of(offsets, text.index("tres")) == 3


def test_a_single_page_document_works() -> None:
    text, offsets = join_pages(["só uma página"])
    assert offsets == [0]
    assert page_span(offsets, 1, len(text)) == (0, len(text))


# ---------------------------------------------------------------- querying


def test_a_position_resolves_to_its_page() -> None:
    text, offsets = join_pages(ARTICLE)

    assert page_of(offsets, text.index("randomly")) == 1
    assert page_of(offsets, text.index("blinded")) == 2
    assert page_of(offsets, text.index("412")) == 3


def test_the_first_character_of_a_page_belongs_to_that_page() -> None:
    """The off-by-one that would report page 8's first line as page 7."""
    _, offsets = join_pages(ARTICLE)
    for number, start in enumerate(offsets, start=1):
        assert page_of(offsets, start) == number
        assert page_of(offsets, start + 1) == number


def test_the_last_character_of_a_page_belongs_to_that_page() -> None:
    text, offsets = join_pages(ARTICLE)
    for number in range(1, len(offsets) + 1):
        _, end = page_span(offsets, number, len(text))
        assert page_of(offsets, end - 1) == number


def test_the_separator_stays_with_the_page_before_it() -> None:
    """Arbitrary but fixed: nothing is quoted from a separator."""
    _, offsets = join_pages(["um", "dois"])
    assert page_of(offsets, len("um")) == 1


def test_every_position_in_the_text_resolves(  # no gaps, no overflow
) -> None:
    text, offsets = join_pages(ARTICLE)
    pages = {page_of(offsets, position) for position in range(len(text))}
    assert pages == {1, 2, 3}


def test_a_position_before_the_text_is_refused() -> None:
    _, offsets = join_pages(ARTICLE)
    with pytest.raises(ValueError, match="before the start"):
        page_of(offsets, -1)


def test_a_document_with_no_pages_has_nothing_to_resolve() -> None:
    with pytest.raises(ValueError, match="no pages"):
        page_of([], 0)


def test_a_page_outside_the_document_is_refused() -> None:
    text, offsets = join_pages(ARTICLE)
    for absent in (0, 4, -1):
        with pytest.raises(ValueError, match="outside"):
            page_span(offsets, absent, len(text))


# ---------------------------------------------------------------- checking


def test_offsets_that_do_not_start_at_zero_are_refused() -> None:
    with pytest.raises(ValueError, match="must start at 0"):
        check_offsets("abc", [1, 2])


def test_offsets_that_do_not_increase_are_refused() -> None:
    with pytest.raises(ValueError, match="increase strictly"):
        check_offsets("abcdef", [0, 3, 3])


def test_an_offset_past_the_end_of_the_text_is_refused() -> None:
    with pytest.raises(ValueError, match="past the end"):
        check_offsets("abc", [0, 99])


def test_no_pages_at_all_is_refused() -> None:
    with pytest.raises(ValueError, match="at least one page"):
        check_offsets("abc", [])


# ---------------------------------------------------------------- assembly


def test_from_pages_checks_what_it_builds() -> None:
    extracted = from_pages(ARTICLE)

    assert extracted.page_count == 3
    assert extracted.char_count == len(extracted.text)
    assert extracted.warnings == ()
    check_offsets(extracted.text, extracted.page_offsets)


def test_warnings_travel_with_the_text() -> None:
    extracted = from_pages(["uma página"], warnings=("página 2 não tem texto",))
    assert extracted.warnings == ("página 2 não tem texto",)
