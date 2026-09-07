"""Tests for PDF validation and content-addressed storage.

Every PDF here is generated in the test. The corpus never enters the
repository.
"""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from rob.errors import MESSAGES, ErrorCode
from rob.storage import MAX_FILE_BYTES, PdfStore, RejectedFile, digest, inspect


def make_pdf(pages: int = 2, text: str = "Participants were blinded.") -> bytes:
    document = pymupdf.open()
    for number in range(pages):
        page = document.new_page()
        page.insert_text((72, 72), f"{text} (page {number + 1})")
    content: bytes = document.tobytes()
    document.close()
    return content


def make_locked_pdf(password: str = "segredo") -> bytes:
    document = pymupdf.open()
    document.new_page()
    content: bytes = document.tobytes(
        encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw=password, owner_pw=password
    )
    document.close()
    return content


@pytest.fixture
def store(tmp_path: Path) -> PdfStore:
    return PdfStore(tmp_path / "pdfs")


# ---------------------------------------------------------------- accepting


def test_a_real_pdf_is_accepted_with_its_page_count(store: PdfStore) -> None:
    stored = store.store(make_pdf(pages=3))

    assert stored.page_count == 3
    assert stored.already_present is False
    assert stored.path.is_file()
    assert store.read(stored.sha256) == store.path_for(stored.sha256).read_bytes()


def test_the_address_is_the_content(store: PdfStore) -> None:
    """Identity is the bytes, so the same article lands in one place."""
    content = make_pdf()
    first = store.store(content)
    second = store.store(content)

    assert first.sha256 == second.sha256 == digest(content)
    assert first.path == second.path
    assert second.already_present is True


def test_two_different_articles_do_not_collide(store: PdfStore) -> None:
    one = store.store(make_pdf(text="Allocation was concealed."))
    two = store.store(make_pdf(text="Outcome assessors were blinded."))
    assert one.path != two.path


def test_the_prefix_directory_keeps_folders_small(store: PdfStore) -> None:
    stored = store.store(make_pdf())
    assert stored.path.parent.name == stored.sha256[:2]
    assert stored.path.name == f"{stored.sha256}.pdf"


def test_no_partial_file_is_left_behind(store: PdfStore) -> None:
    """A crash mid-write must never leave half a file at a hash's address."""
    stored = store.store(make_pdf())
    assert list(stored.path.parent.glob("*.part")) == []


# ---------------------------------------------------------------- refusing


def test_a_file_that_is_not_a_pdf_says_so(store: PdfStore) -> None:
    """A .docx renamed to .pdf must not be reported as damaged."""
    with pytest.raises(RejectedFile) as raised:
        store.store(b"PK\x03\x04 this is a docx")
    assert raised.value.code is ErrorCode.NOT_A_PDF


def test_a_password_protected_pdf_says_so(store: PdfStore) -> None:
    with pytest.raises(RejectedFile) as raised:
        store.store(make_locked_pdf())
    assert raised.value.code is ErrorCode.PDF_PROTECTED


def test_a_damaged_pdf_says_so(store: PdfStore) -> None:
    with pytest.raises(RejectedFile) as raised:
        store.store(b"%PDF-1.7\nisto nao e um pdf de verdade\n")
    assert raised.value.code is ErrorCode.PDF_CORRUPT


def test_an_oversized_file_is_refused_before_it_is_parsed(store: PdfStore) -> None:
    with pytest.raises(RejectedFile) as raised:
        store.store(b"%PDF-" + b"\x00" * MAX_FILE_BYTES)
    assert raised.value.code is ErrorCode.FILE_TOO_LARGE


def test_an_empty_file_is_refused(store: PdfStore) -> None:
    with pytest.raises(RejectedFile) as raised:
        store.store(b"")
    assert raised.value.code is ErrorCode.NOT_A_PDF


def test_a_refused_file_is_not_written(store: PdfStore) -> None:
    """RNF-33: a refusal must leave nothing behind for the next batch to find."""
    with pytest.raises(RejectedFile):
        store.store(b"nao e pdf")
    assert list(store.root.rglob("*")) == []


def test_every_refusal_has_something_to_tell_the_reviewer() -> None:
    for code in (
        ErrorCode.NOT_A_PDF,
        ErrorCode.PDF_PROTECTED,
        ErrorCode.PDF_CORRUPT,
        ErrorCode.FILE_TOO_LARGE,
    ):
        assert MESSAGES[code].what_to_do, code


def test_inspect_does_not_need_a_store() -> None:
    """The check is a pure function, so the queue can re-run it without disk."""
    assert inspect(make_pdf(pages=5)) == 5
