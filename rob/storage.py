"""Where the PDFs live, and what counts as an acceptable one.

Files are content-addressed on disk and never in the database: 227 PDFs of
several MB as BLOBs would inflate the WAL and make copying the database
impractical, which the author will do dozens of times.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pymupdf

from rob.errors import ErrorCode

MAX_FILE_BYTES: Final = 50 * 1024 * 1024
MAX_BATCH_FILES: Final = 50

# Every PDF starts with this
PDF_MAGIC: Final = b"%PDF-"


class RejectedFile(Exception):
    """This file cannot be accepted, and the code says what to tell the reviewer."""

    def __init__(self, code: ErrorCode) -> None:
        super().__init__(str(code))
        self.code = code


@dataclass(frozen=True, slots=True)
class StoredFile:
    sha256: str
    size_bytes: int
    page_count: int
    path: Path
    already_present: bool


def digest(content: bytes) -> str:
    """The sha256 that is the file's identity everywhere in the system."""
    return hashlib.sha256(content).hexdigest()


def inspect(content: bytes) -> int:
    """Check the bytes really are an openable, unlocked PDF; return its page count.

    Raises `RejectedFile` with the code whose message the reviewer will read.
    """
    if len(content) > MAX_FILE_BYTES:
        raise RejectedFile(ErrorCode.FILE_TOO_LARGE)
    if not content.startswith(PDF_MAGIC):
        raise RejectedFile(ErrorCode.NOT_A_PDF)

    try:
        document = pymupdf.open(stream=content, filetype="pdf")
    except Exception as exc:  # pymupdf raises several unrelated types
        raise RejectedFile(ErrorCode.PDF_CORRUPT) from exc

    try:
        if document.needs_pass:
            raise RejectedFile(ErrorCode.PDF_PROTECTED)
        page_count: int = document.page_count
        if page_count < 1:
            raise RejectedFile(ErrorCode.PDF_CORRUPT)
    finally:
        document.close()

    return page_count


class PdfStore:
    """Content-addressed files under `data/pdfs/<sha[:2]>/<sha>.pdf`.

    The two-character prefix keeps any one directory small.
    """

    def __init__(self, root: Path) -> None:
        self.root = root

    def path_for(self, sha256: str) -> Path:
        return self.root / sha256[:2] / f"{sha256}.pdf"

    def exists(self, sha256: str) -> bool:
        return self.path_for(sha256).is_file()

    def read(self, sha256: str) -> bytes:
        return self.path_for(sha256).read_bytes()

    def store(self, content: bytes) -> StoredFile:
        """Validate and write one PDF. Storing the same bytes twice is free.

        The write goes to a temporary name and is then renamed, so a crash
        halfway through cannot leave a half-file at the address of a hash
        that claims to describe it.
        """
        page_count = inspect(content)
        sha256 = digest(content)
        path = self.path_for(sha256)

        if path.is_file():
            return StoredFile(sha256, len(content), page_count, path, already_present=True)

        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".pdf.part")
        temporary.write_bytes(content)
        temporary.replace(path)
        return StoredFile(sha256, len(content), page_count, path, already_present=False)
