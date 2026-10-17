"""Mapping a character position back to the page it came from.

An ordered array of page-start offsets, built while the pages are being
concatenated and queried with a binary search. Pages are disjoint, ordered
intervals covering the whole text — the exact shape binary search is best at.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from itertools import pairwise
from typing import Final

# What goes between two pages in the concatenated text. Its length is what
# keeps the offsets strictly increasing even when a page extracts as empty.
PAGE_SEPARATOR: Final = "\n\n"


def join_pages(pages: Sequence[str]) -> tuple[str, list[int]]:
    """Concatenate page texts and record where each page starts.

    The offsets are counted while building, not by a second pass: before
    appending page p, the current length of the accumulator is its offset.
    """
    offsets: list[int] = []
    position = 0
    for page in pages:
        offsets.append(position)
        position += len(page) + len(PAGE_SEPARATOR)
    return PAGE_SEPARATOR.join(pages), offsets


def page_of(page_offsets: Sequence[int], position: int) -> int:
    """The 1-based page holding this character position.

    The reviewer reads "page 7 of the file" — the sequential index in the
    PDF, never the number printed in the article's footer, which differs in
    journals with continuous pagination.
    """
    if not page_offsets:
        raise ValueError("a document with no pages has no position to resolve")
    if position < 0:
        raise ValueError(f"position {position} is before the start of the text")
    return bisect_right(page_offsets, position)


def page_span(page_offsets: Sequence[int], page: int, text_length: int) -> tuple[int, int]:
    """Where a 1-based page starts and ends in the concatenated text.

    The end excludes the separator, so the span is the page's own text.
    """
    if not 1 <= page <= len(page_offsets):
        raise ValueError(f"page {page} is outside 1..{len(page_offsets)}")
    start = page_offsets[page - 1]
    if page == len(page_offsets):
        return start, text_length
    return start, page_offsets[page] - len(PAGE_SEPARATOR)


def check_offsets(text: str, page_offsets: Sequence[int]) -> None:
    """Raise if the offsets cannot describe this text.

    Called after extraction and in tests: a document whose offsets are wrong
    puts the highlight on the wrong page, which is the one error a reviewer
    would take to be the system lying about where it read.
    """
    if not page_offsets:
        raise ValueError("a document must have at least one page")
    if page_offsets[0] != 0:
        raise ValueError(f"the first page must start at 0, not {page_offsets[0]}")
    for earlier, later in pairwise(page_offsets):
        if later <= earlier:
            raise ValueError(f"offsets must increase strictly: {earlier} then {later}")
    if page_offsets[-1] > len(text):
        raise ValueError(f"page {len(page_offsets)} starts past the end of the text")
